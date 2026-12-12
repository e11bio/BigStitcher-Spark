package net.preibisch.bigstitcher.spark;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Random;
import java.util.function.Supplier;

import org.junit.jupiter.api.Test;

import mpicbg.models.Affine3D;
import mpicbg.models.AffineModel3D;
import mpicbg.models.InterpolatedAffineModel3D;
import mpicbg.models.Model;
import mpicbg.models.RigidModel3D;
import mpicbg.models.Tile;
import mpicbg.models.TileUtil;
import mpicbg.models.TranslationModel3D;
import mpicbg.spim.data.sequence.ViewId;
import net.imglib2.FinalRealInterval;
import net.imglib2.realtransform.Translation3D;
import net.imglib2.util.ValuePair;
import net.preibisch.mvrecon.fiji.spimdata.stitchingresults.PairwiseStitchingResult;
import net.preibisch.mvrecon.fiji.spimdata.stitchingresults.StitchingResults;
import net.preibisch.mvrecon.process.interestpointregistration.global.GlobalOptIterative;
import net.preibisch.mvrecon.process.interestpointregistration.global.convergence.SimpleIterativeConvergenceStrategy;
import net.preibisch.mvrecon.process.interestpointregistration.global.linkremoval.MaxErrorLinkRemoval;
import net.preibisch.mvrecon.process.interestpointregistration.global.pointmatchcreating.strong.ImageCorrelationPointMatchCreator;
import net.preibisch.mvrecon.process.interestpointregistration.pairwise.constellation.grouping.Group;

/**
 * A measurement, not a test (pp-i51n4.5, part 2, item 3): it prints what it found (lines starting MEASURE) and asserts
 * nothing. The class name is outside surefire's default patterns, so a build never runs it; run it by name with
 * {@code -Dtest=DeterminismMeasurements -Dsurefire.failIfNoSpecifiedTests=false}.
 *
 * The Solver's stitching path (setupPointMatchesStitching, which production's pre_solve reaches with -s STITCHING)
 * takes its pairs from the stitching results' HashMap values, unsorted, and hands them to
 * ImageCorrelationPointMatchCreator. The map's keys hash by value (ValuePair of Groups of ViewIds), so the order follows
 * the results' values and the order they were put in. Measured here: the values' order, and the solve it leads to
 * (ONE_ROUND_ITERATIVE in memory, the coloured schedule), for the same results put in the same order twice from fresh
 * objects (as two runs reading one XML do), and put in shuffled orders.
 */
public class DeterminismMeasurements
{
	@Test
	void stitchingPathPairOrderAndSolve()
	{
		measure( "TranslationModel3D", TranslationModel3D::new );
		// pre_solve's own model: -tm AFFINE -rm RIGID, lambda 0.1 by default
		measure( "AffineModel3D regularized by RigidModel3D, lambda 0.1",
				() -> new InterpolatedAffineModel3D<>( new AffineModel3D(), new RigidModel3D(), 0.1 ) );
	}

	< M extends Model< M > > void measure( final String modelName, final Supplier< M > model )
	{
		final String before = System.getProperty( TileUtil.SCHEDULE_PROPERTY );
		System.setProperty( TileUtil.SCHEDULE_PROPERTY, TileUtil.SCHEDULE_COLORED );
		try
		{
			int sameRuns = 0, sameOrderDiffers = 0, sameModelsDiffer = 0;
			int shuffledRuns = 0, shuffledOrderDiffers = 0, shuffledModelsDiffer = 0;
			double largest = 0;
			for ( long seed = 1; seed <= 10; ++seed )
			{
				final Solved reference = solveStitching( seed, 6, 6, 0, model );
				final Solved again = solveStitching( seed, 6, 6, 0, model );
				++sameRuns;
				if ( !reference.order.equals( again.order ) )
					++sameOrderDiffers;
				if ( !Arrays.equals( reference.models, again.models ) )
					++sameModelsDiffer;
				for ( long order = 1; order <= 4; ++order )
				{
					final Solved shuffled = solveStitching( seed, 6, 6, order, model );
					++shuffledRuns;
					if ( !reference.order.equals( shuffled.order ) )
						++shuffledOrderDiffers;
					if ( !Arrays.equals( reference.models, shuffled.models ) )
					{
						++shuffledModelsDiffer;
						for ( int i = 0; i < reference.models.length; ++i )
							largest = Math.max( largest, Math.abs( Double.longBitsToDouble( reference.models[ i ] ) - Double.longBitsToDouble( shuffled.models[ i ] ) ) );
					}
				}
			}
			System.out.printf( "MEASURE item 3, stitching path, %s, 6x6 grid of single-view groups, 60 results, ONE_ROUND_ITERATIVE, coloured "
					+ "schedule: same insertion order from fresh objects, %d runs: the values' order differs in %d, the models in %d; "
					+ "shuffled insertion orders, %d runs: the values' order differs in %d, the models in %d; largest model difference %.3g%n",
					modelName, sameRuns, sameOrderDiffers, sameModelsDiffer, shuffledRuns, shuffledOrderDiffers, shuffledModelsDiffer, largest );
		}
		finally
		{
			if ( before == null )
				System.clearProperty( TileUtil.SCHEDULE_PROPERTY );
			else
				System.setProperty( TileUtil.SCHEDULE_PROPERTY, before );
		}
	}

	static final class Solved
	{
		String order;

		long[] models;
	}

	static < M extends Model< M > > Solved solveStitching( final long seed, final int nx, final int ny, final long orderSeed, final Supplier< M > model )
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
		final List< PairwiseStitchingResult< ViewId > > results = new ArrayList<>();
		for ( int k = 0; k < n; ++k )
			for ( final int other : new int[] { k % nx + 1 < nx ? k + 1 : -1, k + nx < n ? k + nx : -1 } )
			{
				if ( other < 0 )
					continue;
				final double[] shift = new double[ 3 ];
				for ( int d = 0; d < 3; ++d )
					shift[ d ] = truth[ other ][ d ] - truth[ k ][ d ] + 0.3 * rnd.nextGaussian();
				final double[] min = { truth[ other ][ 0 ], truth[ other ][ 1 ], 0 }, max = { truth[ other ][ 0 ] + 100, truth[ other ][ 1 ] + 100, 50 };
				results.add( new PairwiseStitchingResult<>( new ValuePair<>( new Group<>( views.get( k ) ), new Group<>( views.get( other ) ) ),
						new FinalRealInterval( min, max ), new Translation3D( shift ), 0.6 + 0.4 * rnd.nextDouble(), 0.0 ) );
			}
		if ( orderSeed != 0 )
			Collections.shuffle( results, new Random( orderSeed ) );

		final StitchingResults stitchingResults = new StitchingResults();
		for ( final PairwiseStitchingResult< ViewId > result : results )
			stitchingResults.setPairwiseResultForPair( result.pair(), result );

		// as setupPointMatchesStitching takes them
		final List< PairwiseStitchingResult< ViewId > > values = new ArrayList<>( stitchingResults.getPairwiseResults().values() );
		final StringBuilder order = new StringBuilder();
		for ( final PairwiseStitchingResult< ViewId > r : values )
			order.append( r.pair().getA().getViews().iterator().next().getViewSetupId() ).append( '-' )
					.append( r.pair().getB().getViews().iterator().next().getViewSetupId() ).append( ' ' );

		final List< Group< ViewId > > groups = new ArrayList<>();
		for ( final ViewId v : views )
			groups.add( new Group<>( v ) );
		final HashMap< ViewId, Tile< M > > tiles = GlobalOptIterative.computeTiles(
				model.get(),
				false,
				new ImageCorrelationPointMatchCreator( values ),
				new SimpleIterativeConvergenceStrategy( Double.MAX_VALUE, 10000, 200, 3.5, 100, SimpleIterativeConvergenceStrategy.defaultMinMaxError ),
				new MaxErrorLinkRemoval(),
				new ArrayList<>(),
				Arrays.asList( views.get( 0 ) ),
				groups,
				false );

		final Solved out = new Solved();
		out.order = order.toString();
		out.models = new long[ n * 12 ];
		final double[] a = new double[ 12 ];
		for ( int k = 0; k < n; ++k )
		{
			( ( Affine3D< ? > ) tiles.get( views.get( k ) ).getModel() ).toArray( a );
			for ( int i = 0; i < 12; ++i )
				out.models[ 12 * k + i ] = Double.doubleToLongBits( a[ i ] );
		}
		return out;
	}
}
