package net.preibisch.bigstitcher.spark;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.janelia.saalfeldlab.n5.Compression;
import org.janelia.saalfeldlab.n5.DataType;
import org.janelia.saalfeldlab.n5.N5Writer;
import org.janelia.saalfeldlab.n5.imglib2.N5Utils;
import org.janelia.saalfeldlab.n5.universe.StorageFormat;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import net.imglib2.FinalInterval;
import net.imglib2.RandomAccessibleInterval;
import net.imglib2.img.array.ArrayImg;
import net.imglib2.img.array.ArrayImgs;
import net.imglib2.type.numeric.integer.UnsignedByteType;
import net.imglib2.view.Views;

import net.preibisch.bigstitcher.spark.util.N5Util;
import net.preibisch.mvrecon.SimulateUtil;
import net.preibisch.mvrecon.fiji.spimdata.XmlIoSpimData2;
import net.preibisch.mvrecon.process.n5api.N5ApiTools;
import net.preibisch.mvrecon.process.n5api.N5ApiTools.MultiResolutionLevelInfo;
import picocli.CommandLine;

/**
 * zstd's own checksum in the chunks of an OME-ZARR v3 container ({@code --zstdChecksum}).
 *
 * <p>Without it, a damaged chunk mostly reads back as wrong values and nothing says so: the control below flips single
 * bits in a stored chunk and reads wrong voxels. With it, zstd stores a checksum of the decompressed data in every
 * chunk (4 bytes), which zstd compares once it has decoded the chunk's whole frame, and the damage is refused.
 *
 * <p>n5's reader stops once it has the chunk's voxels. It hands zstd 131,075 compressed bytes at a time, so for a
 * chunk whose compressed length leaves a remainder of 1 to 4 bytes it never reaches the checksum: about 1 in 33,000
 * chunks larger than that. zarr-python and TensorStore decode the whole frame.
 *
 * <p>The path under test is the one a render takes: {@link CreateFusionContainer}'s options give the compression,
 * {@link N5ApiTools#setupMultiResolutionPyramid} creates the levels with it, and {@link SparkFusion}'s two block
 * writers, {@link N5Utils#saveBlock} for level 0 and {@link N5ApiTools#writeDownsampledBlock5dOMEZARR} for the others,
 * compress each chunk as the stored level says. One test runs the command itself on the simulated beads; the Spark job
 * that fuses is not run here.
 */
public class TestZstdChecksum
{
	/** Edges of a chunk that n5 hands zstd whole, and of one it hands over in pieces, as it does a render's 128 cubed. */
	private static final int SMALL = 16, LARGE = 64;

	/** Single-bit changes tried on one stored chunk. */
	private static final int FLIPS = 64;

	@TempDir
	Path tmp;

	// --- the option -------------------------------------------------------------------------------

	private static CommandLine commandLine( final String... options )
	{
		final CommandLine commandLine = new CommandLine( new CreateFusionContainer() );
		commandLine.parseArgs( Stream.concat( Stream.of( "-x", "in.xml", "-o", "out.ome.zarr" ), Stream.of( options ) )
				.toArray( String[]::new ) );
		return commandLine;
	}

	/** The compression {@link CreateFusionContainer} creates every level with, given these options. */
	private static Compression compression( final String... options )
	{
		return ( ( CreateFusionContainer ) commandLine( options ).getCommand() ).containerCompression();
	}

	@Test
	public void theOptionIsOffUnlessAskedFor()
	{
		assertEquals( Boolean.FALSE, commandLine().getCommandSpec().findOption( "--zstdChecksum" ).getValue() );
		assertEquals( Boolean.TRUE, commandLine( "--zstdChecksum" ).getCommandSpec().findOption( "--zstdChecksum" ).getValue() );
	}

	@Test
	public void aContainerOrCodecThatCannotCarryItIsRefusedByName()
	{
		for ( final String[] other : new String[][] {
				{ "-s", "ZARR2" }, { "-s", "N5" }, { "-s", "HDF5" },
				{ "-c", "Gzip" }, { "-c", "Blosc" }, { "-c", "Raw" } } )
		{
			final IllegalArgumentException refused = assertThrows( IllegalArgumentException.class,
					() -> compression( "--zstdChecksum", other[ 0 ], other[ 1 ] ), String.join( " ", other ) );
			assertTrue( refused.getMessage().contains( "--zstdChecksum" )
					&& refused.getMessage().contains( String.join( " ", other ) ), refused.getMessage() );
		}
	}

	/** The command as a caller runs it: its exit status. */
	private static int run( final Path xml, final Path root, final String... options )
	{
		return new CommandLine( new CreateFusionContainer() ).execute(
				Stream.concat( Stream.of( "-x", xml.toString(), "-o", root.toString(), "-d", "UINT8", "--multiRes" ), Stream.of( options ) )
						.toArray( String[]::new ) );
	}

	@Test
	public void theCommandWritesItOrEndsWithExitOneAndNoContainer() throws Exception
	{
		final Path xml = tmp.resolve( "dataset.xml" );
		new XmlIoSpimData2().save( SimulateUtil.setUp(), xml.toUri() );

		final Path refused = tmp.resolve( "refused.ome.zarr" );
		assertEquals( 1, run( xml, refused, "--zstdChecksum", "-s", "ZARR2" ), "the refusal's exit status" );
		assertFalse( Files.exists( refused ), "the refused command created " + refused );

		final Path asked = tmp.resolve( "asked.ome.zarr" ), unasked = tmp.resolve( "unasked.ome.zarr" );
		assertEquals( 0, run( xml, asked, "--zstdChecksum" ) );
		assertEquals( 0, run( xml, unasked ) );
		assertTrue( zstd( asked, 0 ).get( "checksum" ).getAsBoolean(), "the command's container, asked for a checksum" );
		assertFalse( zstd( unasked, 0 ).get( "checksum" ).getAsBoolean(), "the command's container, not asked for one" );
	}

	// --- what is stored ---------------------------------------------------------------------------

	/**
	 * A two-level container as {@link CreateFusionContainer} makes it, each level written as {@link SparkFusion} does:
	 * level 0 one shard of two chunks per axis (or those chunks, unsharded), level 1 one chunk.
	 */
	private Path container( final Compression compression, final int chunk, final boolean sharded ) throws Exception
	{
		final int shard = 2 * chunk;
		final Path root = tmp.resolve( "fused.ome.zarr" );
		try ( final N5Writer n5 = N5Util.createN5Writer( root.toUri(), StorageFormat.ZARR ) )
		{
			final MultiResolutionLevelInfo[] levels = N5ApiTools.setupMultiResolutionPyramid(
					n5,
					level -> "/" + level,
					DataType.UINT8,
					new long[] { shard, shard, shard, 1, 1 },
					compression,
					new int[] { chunk, chunk, chunk, 1, 1 },
					new int[][] { { 1, 1, 1, 1, 1 }, { 2, 2, 2, 1, 1 } },
					sharded,
					sharded ? new int[] { shard, shard, shard, 1, 1 } : null );

			N5Utils.saveBlock( Views.addDimension( Views.addDimension( noise( shard ), 0, 0 ), 0, 0 ), n5, levels[ 0 ].dataset, new long[ 5 ] );
			N5ApiTools.writeDownsampledBlock5dOMEZARR( n5, levels[ 1 ], levels[ 0 ],
					new long[][] { { 0, 0, 0 }, { chunk, chunk, chunk }, { 0, 0, 0 } }, 0, 0 );
		}
		return root;
	}

	/** Seeded noise around a grey level, which zstd compresses, but not to nothing: much like microscopy. */
	private static ArrayImg< UnsignedByteType, ? > noise( final int edge )
	{
		final ArrayImg< UnsignedByteType, ? > img = ArrayImgs.unsignedBytes( edge, edge, edge );
		final Random random = new Random( 5 );
		img.forEach( p -> p.set( Math.min( 255, Math.max( 0, ( int ) Math.round( 120 + 10 * random.nextGaussian() ) ) ) ) );
		return img;
	}

	/** The zstd codec's configuration in a level's {@code zarr.json}, inside its shards if it has them. */
	private static JsonObject zstd( final Path root, final int level ) throws Exception
	{
		final String json = new String( Files.readAllBytes( root.resolve( level + "/zarr.json" ) ) );
		return zstd( JsonParser.parseString( json ).getAsJsonObject().getAsJsonArray( "codecs" ), json );
	}

	private static JsonObject zstd( final JsonArray codecs, final String json )
	{
		for ( final JsonElement element : codecs )
		{
			final JsonObject codec = element.getAsJsonObject();
			final String name = codec.get( "name" ).getAsString();
			if ( "zstd".equals( name ) )
				return codec.getAsJsonObject( "configuration" );
			if ( "sharding_indexed".equals( name ) )
				return zstd( codec.getAsJsonObject( "configuration" ).getAsJsonArray( "codecs" ), json );
		}
		throw new AssertionError( "no zstd codec in " + json );
	}

	/** The one file that holds a level's first chunk: its shard, or the chunk itself without shards. */
	private static Path firstFile( final Path root, final int level ) throws Exception
	{
		final Path first = root.resolve( level + "/c/0/0/0/0/0" );
		assertTrue( Files.isRegularFile( first ), "level " + level + " wrote no " + first );
		return first;
	}

	/** Offset and size of a shard's first chunk, from the index at the shard's end: 8 such pairs, then a crc32c. */
	private static int[] firstChunk( final byte[] shard )
	{
		final int index = 16 * 8 + 4;
		final ByteBuffer entries = ByteBuffer.wrap( shard, shard.length - index, index ).order( ByteOrder.LITTLE_ENDIAN );
		return new int[] { ( int ) entries.getLong(), ( int ) entries.getLong() };
	}

	/** Whether the zstd frame at {@code offset} says it carries a checksum (RFC 8878: bit 2 of its descriptor byte). */
	private static boolean frameHasChecksum( final byte[] bytes, final int offset )
	{
		assertEquals( 0xFD2FB528, ByteBuffer.wrap( bytes, offset, 4 ).order( ByteOrder.LITTLE_ENDIAN ).getInt(),
				"no zstd frame at " + offset );
		return ( bytes[ offset + 4 ] & 0x04 ) != 0;
	}

	private static void assertEveryLevelCarriesIt( final Path root, final boolean sharded, final boolean expected ) throws Exception
	{
		for ( int level = 0; level < 2; ++level )
		{
			assertEquals( expected, zstd( root, level ).get( "checksum" ).getAsBoolean(), "the codec of level " + level );
			assertEquals( 3, zstd( root, level ).get( "level" ).getAsInt(), "the compression level of level " + level );
			final byte[] bytes = Files.readAllBytes( firstFile( root, level ) );
			assertEquals( expected, frameHasChecksum( bytes, sharded ? firstChunk( bytes )[ 0 ] : 0 ), "a chunk of level " + level );
		}
	}

	@Test
	public void withoutTheOptionNoLevelCarriesAChecksum() throws Exception
	{
		assertEveryLevelCarriesIt( container( compression(), SMALL, true ), true, false );
	}

	@Test
	public void withTheOptionEveryLevelAndTheChunksWrittenIntoItCarryOne() throws Exception
	{
		assertEveryLevelCarriesIt( container( compression( "--zstdChecksum" ), SMALL, true ), true, true );
	}

	@Test
	public void withTheOptionAContainerWithoutShardsCarriesOneToo() throws Exception
	{
		assertEveryLevelCarriesIt( container( compression( "--zstdChecksum" ), SMALL, false ), false, true );
	}

	// --- what a reader does with damage -----------------------------------------------------------

	/** What n5's reader made of {@link #FLIPS} damaged copies of a level's first chunk. */
	private static class Damage
	{
		int silentlyWrong, refusedForItsChecksum, refusedOtherwise;
	}

	/** Reads the first chunk of level 0 after each of {@link #FLIPS} single-bit changes to it. */
	private static Damage damage( final Path root, final int chunk ) throws Exception
	{
		final Path shard = firstFile( root, 0 );
		final byte[] whole = Files.readAllBytes( shard );
		final int[] stored = firstChunk( whole );
		final byte[] expected = voxels( noise( 2 * chunk ), chunk );
		assertArrayEquals( expected, read( root, chunk ), "the undamaged chunk does not read back as written" );

		final Damage damage = new Damage();
		final Random random = new Random( 7 );
		for ( int i = 0; i < FLIPS; ++i )
		{
			final byte[] damaged = whole.clone();
			final int bit = random.nextInt( stored[ 1 ] * 8 );
			damaged[ stored[ 0 ] + bit / 8 ] ^= ( byte ) ( 1 << ( bit % 8 ) );
			Files.write( shard, damaged );
			try
			{
				if ( !Arrays.equals( expected, read( root, chunk ) ) )
					++damage.silentlyWrong;
			}
			catch ( final RuntimeException refused )
			{
				if ( forItsChecksum( refused ) )
					++damage.refusedForItsChecksum;
				else
					++damage.refusedOtherwise;
			}
		}
		Files.write( shard, whole );
		return damage;
	}

	/** Whether zstd decoded the frame and refused it for its checksum, rather than failing to decode it. */
	private static boolean forItsChecksum( final Throwable refused )
	{
		for ( Throwable cause = refused; cause != null; cause = cause.getCause() )
			if ( String.valueOf( cause.getMessage() ).contains( "doesn't match checksum" ) )
				return true;
		return false;
	}

	/** The first chunk of level 0 through n5's own reader, with nothing cached between calls. */
	private static byte[] read( final Path root, final int chunk )
	{
		try ( final N5Writer n5 = N5Util.createN5Writer( root.toUri(), StorageFormat.ZARR ) )
		{
			final RandomAccessibleInterval< UnsignedByteType > level0 = N5Utils.open( n5, "/0" );
			return voxels( Views.hyperSlice( Views.hyperSlice( level0, 4, 0 ), 3, 0 ), chunk );
		}
	}

	/** The first {@code edge} cubed voxels of an image. */
	private static byte[] voxels( final RandomAccessibleInterval< UnsignedByteType > img, final int edge )
	{
		final byte[] voxels = new byte[ edge * edge * edge ];
		int i = 0;
		for ( final UnsignedByteType voxel : Views.flatIterable( Views.interval( img, new FinalInterval( edge, edge, edge ) ) ) )
			voxels[ i++ ] = voxel.getByte();
		return voxels;
	}

	@Test
	public void withTheOptionNoDamagedChunkReadsBackWrong() throws Exception
	{
		for ( final int chunk : new int[] { SMALL, LARGE } )
		{
			final Path root = container( compression( "--zstdChecksum" ), chunk, true );
			final int stored = firstChunk( Files.readAllBytes( firstFile( root, 0 ) ) )[ 1 ];
			assertEquals( chunk == LARGE, stored > 131075, "a chunk of " + chunk + " cubed is stored in " + stored + " bytes" );
			final Damage damage = damage( root, chunk );
			assertEquals( 0, damage.silentlyWrong,
					"of " + FLIPS + " single-bit changes to a chunk of " + chunk + " cubed, the number read back as wrong voxels" );
			assertTrue( damage.refusedForItsChecksum > FLIPS / 2, "only " + damage.refusedForItsChecksum + " of " + FLIPS
					+ " were refused for the checksum, " + damage.refusedOtherwise + " otherwise" );
			delete( root );
		}
	}

	@Test
	public void controlWithoutItADamagedChunkReadsBackWrong() throws Exception
	{
		for ( final int chunk : new int[] { SMALL, LARGE } )
		{
			final Path root = container( compression(), chunk, true );
			final Damage damage = damage( root, chunk );
			System.out.println( "without the checksum, " + damage.silentlyWrong + " of " + FLIPS
					+ " single-bit changes to a chunk of " + chunk + " cubed read back as wrong voxels" );
			assertTrue( damage.silentlyWrong > 0, "no change read back wrong, so this class no longer sees what the checksum is for" );
			delete( root );
		}
	}

	private static void delete( final Path root ) throws Exception
	{
		try ( final Stream< Path > files = Files.walk( root ) )
		{
			for ( final Path file : files.sorted( Comparator.reverseOrder() ).collect( Collectors.toList() ) )
				Files.delete( file );
		}
	}
}
