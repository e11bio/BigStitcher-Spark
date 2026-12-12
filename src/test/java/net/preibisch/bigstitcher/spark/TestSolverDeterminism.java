package net.preibisch.bigstitcher.spark;

import static org.junit.jupiter.api.Assertions.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.Test;

import mpicbg.models.Affine3D;
import mpicbg.models.AffineModel3D;
import mpicbg.models.InterpolatedAffineModel3D;
import mpicbg.models.RigidModel3D;
import mpicbg.models.Tile;
import mpicbg.models.TileUtil;
import mpicbg.spim.data.sequence.ViewId;
import net.imglib2.util.Pair;
import net.imglib2.util.ValuePair;
import net.preibisch.legacy.mpicbg.PointMatchGeneric;
import net.preibisch.mvrecon.fiji.plugin.interestpointregistration.global.GlobalOptimizationParameters;
import net.preibisch.mvrecon.fiji.plugin.interestpointregistration.global.GlobalOptimizationParameters.GlobalOptType;
import net.preibisch.mvrecon.fiji.spimdata.interestpoints.InterestPoint;
import net.preibisch.mvrecon.process.interestpointregistration.global.GlobalOptIterative;
import net.preibisch.mvrecon.process.interestpointregistration.global.convergence.SimpleIterativeConvergenceStrategy;
import net.preibisch.mvrecon.process.interestpointregistration.global.linkremoval.MaxErrorLinkRemoval;
import net.preibisch.mvrecon.process.interestpointregistration.global.pointmatchcreating.strong.InterestPointMatchCreator;
import net.preibisch.mvrecon.process.interestpointregistration.pairwise.PairwiseResult;
import net.preibisch.mvrecon.process.interestpointregistration.pairwise.constellation.grouping.Group;
import picocli.CommandLine;

/**
 * Determinism properties of the e11bio fork's Solver (pp-i51n4.5), on generated inputs.
 *
 * - b2da21d: the interest-point pairs are put in one canonical order whatever order they came in, and so the same
 *   correspondences give a bit-identical solve (ONE_ROUND_ITERATIVE, run in memory, with the solve's own model, an
 *   affine regularized by a rigid with lambda 0.1, and the coloured schedule production uses) whatever order the
 *   matching pool finished them in.
 * - 96adea7: --minMaxError reaches the iterative methods' convergence strategy, and its default is mvrecon's.
 */
public class TestSolverDeterminism
{
	static final String LABEL_A = "beads", LABEL_B = "nuclei";

	@Test
	void theCanonicalPairOrderDoesNotDependOnTheInputOrder()
	{
		for ( long seed = 1; seed <= 20; ++seed )
		{
			final List< Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > > generated = labelledPairs( seed, 40 );
			String reference = null;
			for ( long order = 0; order < 6; ++order )
			{
				final List< Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > > pairs = new ArrayList<>( generated );
				Collections.shuffle( pairs, new Random( order ) );
				Solver.inCanonicalPairOrder( pairs );
				final StringBuilder positions = new StringBuilder();
				for ( final Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > p : pairs )
					positions.append( generated.indexOf( p ) ).append( ' ' );
				if ( reference == null )
					reference = positions.toString();
				else
					assertEquals( reference, positions.toString(), "seed " + seed + ", order " + order + ": the pairs' order depends on the order they came in" );
			}
		}
	}

	@Test
	void theSameCorrespondencesInAnyOrderGiveABitIdenticalSolve()
	{
		final String before = System.getProperty( TileUtil.SCHEDULE_PROPERTY );
		System.setProperty( TileUtil.SCHEDULE_PROPERTY, TileUtil.SCHEDULE_COLORED );
		try
		{
			for ( long seed = 1; seed <= 5; ++seed )
			{
				long[] reference = null;
				for ( long order = 0; order < 4; ++order )
				{
					final long[] models = solve( seed, 4, 4, order );
					if ( reference == null )
						reference = models;
					else
						assertArrayEquals( reference, models, "seed " + seed + ", order " + order
								+ ": the same correspondences, finished in another order, gave a different solve" );
				}
			}
		}
		finally
		{
			if ( before == null )
				System.clearProperty( TileUtil.SCHEDULE_PROPERTY );
			else
				System.setProperty( TileUtil.SCHEDULE_PROPERTY, before );
		}
	}

	@Test
	void minMaxErrorReachesTheIterativeStrategy()
	{
		final GlobalOptimizationParameters parameters =
				new GlobalOptimizationParameters( 3.5, 100, GlobalOptType.TWO_ROUND_ITERATIVE, false, false );

		final Solver floored = new Solver();
		new CommandLine( floored ).parseArgs( "-x", "unused.xml", "-s", "IP", "--minMaxError", "1.25" );
		assertEquals( 1.25, floored.iterativeConvergenceStrategy( parameters ).getMinMaxError(),
				"--minMaxError 1.25 did not reach the iterative methods' convergence strategy" );

		final Solver byDefault = new Solver();
		new CommandLine( byDefault ).parseArgs( "-x", "unused.xml", "-s", "IP" );
		assertEquals( SimpleIterativeConvergenceStrategy.defaultMinMaxError, byDefault.iterativeConvergenceStrategy( parameters ).getMinMaxError(),
				"without --minMaxError the strategy's floor is not mvrecon's default" );
	}

	/** {@code count} pairs with distinct (view A, view B, label A, label B), in generation order. */
	static List< Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > > labelledPairs( final long seed, final int count )
	{
		final Random rnd = new Random( seed );
		final List< Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > > out = new ArrayList<>();
		final List< String > seen = new ArrayList<>();
		while ( out.size() < count )
		{
			final int a = rnd.nextInt( 30 ), b = a + 1 + rnd.nextInt( 30 );
			final String la = rnd.nextBoolean() ? LABEL_A : LABEL_B, lb = rnd.nextBoolean() ? LABEL_A : LABEL_B;
			final String key = a + "," + b + "," + la + "," + lb;
			if ( seen.contains( key ) )
				continue;
			seen.add( key );
			final PairwiseResult< InterestPoint > result = new PairwiseResult<>( false );
			result.setLabelA( la );
			result.setLabelB( lb );
			out.add( new ValuePair<>( new ValuePair<>( new ViewId( 0, a ), new ViewId( 0, b ) ), result ) );
		}
		return out;
	}

	/**
	 * A grid of {@code nx} by {@code ny} views, neighbours sharing 8 noisy interest-point correspondences, put in the
	 * order {@code orderSeed} draws (as a pool might finish them), then in the canonical order, and solved in memory with
	 * ONE_ROUND_ITERATIVE: every view's model as bits, in view order. Every object is built fresh.
	 */
	static long[] solve( final long seed, final int nx, final int ny, final long orderSeed )
	{
		final Random rnd = new Random( seed );
		final int n = nx * ny;
		final double[][] truth = new double[ n ][];
		final List< ViewId > views = new ArrayList<>();
		for ( int k = 0; k < n; ++k )
		{
			truth[ k ] = new double[] { ( k % nx ) * 90 + 2 * rnd.nextGaussian(), ( k / nx ) * 90 + 2 * rnd.nextGaussian(), rnd.nextGaussian() };
			views.add( new ViewId( 0, k ) );
		}

		final List< Pair< Pair< ViewId, ViewId >, PairwiseResult< ? > > > pairs = new ArrayList<>();
		int id = 0;
		for ( int k = 0; k < n; ++k )
			for ( final int other : new int[] { k % nx + 1 < nx ? k + 1 : -1, k + nx < n ? k + nx : -1 } )
			{
				if ( other < 0 )
					continue;
				final List< PointMatchGeneric< InterestPoint > > inliers = new ArrayList<>();
				for ( int i = 0; i < 8; ++i )
				{
					final double[] w = { truth[ k ][ 0 ] + 80 + 20 * rnd.nextDouble(), truth[ k ][ 1 ] + 100 * rnd.nextDouble(), 50 * rnd.nextDouble() };
					final double[] la = new double[ 3 ], lb = new double[ 3 ];
					for ( int d = 0; d < 3; ++d )
					{
						la[ d ] = w[ d ] - truth[ k ][ d ] + 0.3 * rnd.nextGaussian();
						lb[ d ] = w[ d ] - truth[ other ][ d ] + 0.3 * rnd.nextGaussian();
					}
					inliers.add( new PointMatchGeneric<>( new InterestPoint( id++, la ), new InterestPoint( id++, lb ), 1.0 ) );
				}
				final PairwiseResult< InterestPoint > result = new PairwiseResult<>( false );
				result.setLabelA( LABEL_A );
				result.setLabelB( LABEL_A );
				result.setInliers( inliers, 0.0 );
				pairs.add( new ValuePair<>( new ValuePair<>( views.get( k ), views.get( other ) ), result ) );
			}

		if ( orderSeed != 0 )
			Collections.shuffle( pairs, new Random( orderSeed ) );
		Solver.inCanonicalPairOrder( pairs );

		final Map< ViewId, Map< String, Double > > labelMap = new HashMap<>();
		final List< Group< ViewId > > groups = new ArrayList<>();
		for ( final ViewId v : views )
		{
			labelMap.put( v, new HashMap<>( Map.of( LABEL_A, 1.0 ) ) );
			groups.add( new Group<>( v ) );
		}

		final HashMap< ViewId, Tile< InterpolatedAffineModel3D< AffineModel3D, RigidModel3D > > > tiles = GlobalOptIterative.computeTiles(
				new InterpolatedAffineModel3D<>( new AffineModel3D(), new RigidModel3D(), 0.1 ),
				false,
				new InterestPointMatchCreator( pairs, labelMap ),
				new SimpleIterativeConvergenceStrategy( Double.MAX_VALUE, 10000, 200, 3.5, 100, SimpleIterativeConvergenceStrategy.defaultMinMaxError ),
				new MaxErrorLinkRemoval(),
				new ArrayList<>(),
				Arrays.asList( views.get( 0 ) ),
				groups,
				false );

		final long[] out = new long[ n * 12 ];
		final double[] a = new double[ 12 ];
		for ( int k = 0; k < n; ++k )
		{
			( ( Affine3D< ? > ) tiles.get( views.get( k ) ).getModel() ).toArray( a );
			for ( int i = 0; i < 12; ++i )
				out[ 12 * k + i ] = Double.doubleToLongBits( a[ i ] );
		}
		return out;
	}
}
